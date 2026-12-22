"""Tests for workspace module."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from text_fetch.common import file_identity
from text_fetch.query import SearchConfig
from text_fetch.workspace import (
    DOIIndex,
    SearchRecord,
    Workspace,
    WorkspaceError,
    WorkspaceManifest,
)

# =============================================================================
# DOIIndex Tests
# =============================================================================


class TestDOIIndex:
    """Tests for DOIIndex class."""

    def test_init_empty(self, tmp_path: Path) -> None:
        """Test initializing empty DOI index."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        assert len(index) == 0
        assert not index_path.exists()  # Not created until first save

    def test_add_and_contains(self, tmp_path: Path) -> None:
        """Test adding DOI and checking existence."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/test", "valid/test.xml", "pmc", "search_001")

        assert index.contains("10.1234/test")
        assert len(index) == 1
        assert index_path.exists()

    def test_case_insensitive(self, tmp_path: Path) -> None:
        """Test DOI lookup is case-insensitive."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/TEST", "valid/test.xml", "pmc", "search_001")

        assert index.contains("10.1234/test")
        assert index.contains("10.1234/TEST")
        assert index.contains("10.1234/Test")
        assert index.contains("  10.1234/test  ")  # Whitespace stripped

    def test_get(self, tmp_path: Path) -> None:
        """Test getting DOI metadata."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/test", "valid/test.xml", "pmc", "search_001")
        result = index.get("10.1234/test")

        assert result is not None
        assert result["file"] == "valid/test.xml"
        assert result["source"] == "pmc"
        assert result["search_id"] == "search_001"
        assert "added" in result

    def test_get_not_found(self, tmp_path: Path) -> None:
        """Test getting non-existent DOI."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        result = index.get("10.1234/nonexistent")
        assert result is None

    def test_remove(self, tmp_path: Path) -> None:
        """Test removing DOI from index."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/test", "valid/test.xml", "pmc", "search_001")
        assert index.contains("10.1234/test")

        result = index.remove("10.1234/test")
        assert result is True
        assert not index.contains("10.1234/test")

    def test_remove_not_found(self, tmp_path: Path) -> None:
        """Test removing non-existent DOI."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        result = index.remove("10.1234/nonexistent")
        assert result is False

    def test_clear(self, tmp_path: Path) -> None:
        """Test clearing all DOIs."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/test1", "valid/test1.xml", "pmc", "search_001")
        index.add("10.1234/test2", "valid/test2.xml", "pmc", "search_001")
        assert len(index) == 2

        index.clear()
        assert len(index) == 0

    def test_persistence(self, tmp_path: Path) -> None:
        """Test DOI index persists to disk."""
        index_path = tmp_path / "doi_index.json"

        # Create and populate
        index1 = DOIIndex(index_path)
        index1.add("10.1234/test", "valid/test.xml", "pmc", "search_001")

        # Load in new instance
        index2 = DOIIndex(index_path)
        assert index2.contains("10.1234/test")

    def test_iteration(self, tmp_path: Path) -> None:
        """Test iterating over DOIs."""
        index_path = tmp_path / "doi_index.json"
        index = DOIIndex(index_path)

        index.add("10.1234/test1", "valid/test1.xml", "pmc", "search_001")
        index.add("10.1234/test2", "valid/test2.xml", "pmc", "search_001")

        dois = list(index)
        assert len(dois) == 2
        assert "10.1234/test1" in dois
        assert "10.1234/test2" in dois


# =============================================================================
# WorkspaceManifest Tests
# =============================================================================


class TestWorkspaceManifest:
    """Tests for WorkspaceManifest dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        manifest = WorkspaceManifest()

        assert manifest.version == "1.0"
        assert manifest.created == ""
        assert manifest.updated == ""
        assert manifest.name == ""
        assert manifest.statistics == {}

    def test_to_dict(self) -> None:
        """Test conversion to dictionary."""
        manifest = WorkspaceManifest(
            version="1.0",
            created="2025-01-01T00:00:00",
            updated="2025-01-02T00:00:00",
            name="test-corpus",
            statistics={"total_valid": 10},
        )

        data = manifest.to_dict()

        assert data["version"] == "1.0"
        assert data["created"] == "2025-01-01T00:00:00"
        assert data["updated"] == "2025-01-02T00:00:00"
        assert data["name"] == "test-corpus"
        assert data["statistics"]["total_valid"] == 10

    def test_from_dict(self) -> None:
        """Test creation from dictionary."""
        data = {
            "version": "1.0",
            "created": "2025-01-01T00:00:00",
            "name": "test-corpus",
            "statistics": {"total_valid": 10},
        }

        manifest = WorkspaceManifest.from_dict(data)

        assert manifest.version == "1.0"
        assert manifest.created == "2025-01-01T00:00:00"
        assert manifest.name == "test-corpus"
        assert manifest.statistics["total_valid"] == 10


# =============================================================================
# SearchRecord Tests
# =============================================================================


class TestSearchRecord:
    """Tests for SearchRecord dataclass."""

    def test_to_dict(self) -> None:
        """Test conversion to dictionary."""
        record = SearchRecord(
            id="search_001",
            timestamp="2025-01-01T00:00:00",
            config={"author": "hlavacek ws"},
            command="text-fetch europepmc fetch --author 'hlavacek ws'",
            statistics={"fetched": 10, "valid": 8},
        )

        data = record.to_dict()

        assert data["id"] == "search_001"
        assert data["timestamp"] == "2025-01-01T00:00:00"
        assert data["config"]["author"] == "hlavacek ws"
        assert data["statistics"]["valid"] == 8

    def test_from_dict(self) -> None:
        """Test creation from dictionary."""
        data = {
            "id": "search_001",
            "timestamp": "2025-01-01T00:00:00",
            "config": {"author": "hlavacek ws"},
            "command": "text-fetch europepmc fetch",
            "statistics": {"fetched": 10},
        }

        record = SearchRecord.from_dict(data)

        assert record.id == "search_001"
        assert record.config["author"] == "hlavacek ws"


# =============================================================================
# Workspace Tests
# =============================================================================


class TestWorkspace:
    """Tests for Workspace class."""

    def test_init(self, tmp_path: Path) -> None:
        """Test workspace initialization."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        assert ws.path == ws_path.resolve()
        assert ws.is_workspace()
        assert (ws_path / ".text-fetch").exists()
        assert (ws_path / ".text-fetch" / "workspace.json").exists()
        assert (ws_path / ".text-fetch" / "searches").exists()
        assert (ws_path / "valid").exists()
        assert (ws_path / "incomplete").exists()

    def test_init_with_name(self, tmp_path: Path) -> None:
        """Test workspace initialization with custom name."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path, name="My Research Corpus")

        assert ws.manifest.name == "My Research Corpus"

    def test_init_default_name(self, tmp_path: Path) -> None:
        """Test workspace uses directory name by default."""
        ws_path = tmp_path / "my-corpus"
        ws = Workspace.init(ws_path)

        assert ws.manifest.name == "my-corpus"

    def test_init_already_exists(self, tmp_path: Path) -> None:
        """Test error when workspace already exists."""
        ws_path = tmp_path / "corpus"
        Workspace.init(ws_path)

        with pytest.raises(WorkspaceError, match="already exists"):
            Workspace.init(ws_path)

    def test_load(self, tmp_path: Path) -> None:
        """Test loading existing workspace."""
        ws_path = tmp_path / "corpus"
        Workspace.init(ws_path, name="Test Corpus")

        ws = Workspace.load(ws_path)

        assert ws.manifest.name == "Test Corpus"
        assert ws.is_workspace()

    def test_load_not_workspace(self, tmp_path: Path) -> None:
        """Test error loading non-workspace directory."""
        with pytest.raises(WorkspaceError, match="Not a workspace"):
            Workspace.load(tmp_path)

    def test_load_or_init_new(self, tmp_path: Path) -> None:
        """Test load_or_init creates new workspace."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.load_or_init(ws_path, name="New Corpus")

        assert ws.manifest.name == "New Corpus"
        assert ws.is_workspace()

    def test_load_or_init_existing(self, tmp_path: Path) -> None:
        """Test load_or_init loads existing workspace."""
        ws_path = tmp_path / "corpus"
        Workspace.init(ws_path, name="Existing Corpus")

        ws = Workspace.load_or_init(ws_path, name="Different Name")

        # Should use existing name
        assert ws.manifest.name == "Existing Corpus"

    def test_has_doi(self, tmp_path: Path) -> None:
        """Test DOI existence check."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        assert not ws.has_doi("10.1234/test")

        ws.add_file("<article/>", "10.1234/test", "pmc", "search_001", True)

        assert ws.has_doi("10.1234/test")
        assert ws.has_doi("10.1234/TEST")  # Case insensitive

    def test_add_file_valid(self, tmp_path: Path) -> None:
        """Test adding valid file to workspace."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result = ws.add_file(
            "<article>test</article>",
            "10.1234/test",
            "pmc",
            "search_001",
            is_valid=True,
        )

        assert result is not None
        assert result.exists()
        assert result.parent.name == "valid"
        assert ws.has_doi("10.1234/test")

    def test_add_file_incomplete(self, tmp_path: Path) -> None:
        """Test adding incomplete file to workspace."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result = ws.add_file(
            "<article>test</article>",
            "10.1234/test",
            "pmc",
            "search_001",
            is_valid=False,
        )

        assert result is not None
        assert result.exists()
        assert result.parent.name == "incomplete"

    def test_add_file_duplicate_skipped(self, tmp_path: Path) -> None:
        """Test duplicate DOI is skipped."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result1 = ws.add_file(
            "<article>first</article>",
            "10.1234/test",
            "pmc",
            "search_001",
            is_valid=True,
        )
        result2 = ws.add_file(
            "<article>second</article>",
            "10.1234/test",
            "pmc",
            "search_002",
            is_valid=True,
        )

        assert result1 is not None
        assert result2 is None  # Skipped duplicate

        stats = ws.get_statistics()
        assert stats["duplicates_skipped"] == 1

    def test_record_duplicate_skip(self, tmp_path: Path) -> None:
        """Test manually recording duplicate skips."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        # Record skips without going through add_file
        ws.record_duplicate_skip("10.1234/skip1")
        ws.record_duplicate_skip("10.1234/skip2")
        ws.record_duplicate_skip("10.1234/skip3")

        stats = ws.get_statistics()
        assert stats["duplicates_skipped"] == 3

    def test_record_duplicate_skip_persists(self, tmp_path: Path) -> None:
        """Test duplicate skip counter persists across sessions."""
        ws_path = tmp_path / "corpus"

        # Session 1: record skips
        ws1 = Workspace.init(ws_path)
        ws1.record_duplicate_skip("10.1234/skip1")
        ws1.record_duplicate_skip("10.1234/skip2")

        # Session 2: load and verify
        ws2 = Workspace.load(ws_path)
        stats = ws2.get_statistics()
        assert stats["duplicates_skipped"] == 2

        # Record more skips
        ws2.record_duplicate_skip("10.1234/skip3")
        stats2 = ws2.get_statistics()
        assert stats2["duplicates_skipped"] == 3

    def test_add_file_no_doi(self, tmp_path: Path) -> None:
        """Test adding file without DOI."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result = ws.add_file(
            "<article>test</article>",
            doi=None,
            source="pmc",
            search_id="search_001",
            is_valid=True,
        )

        assert result is not None
        assert result.exists()
        assert "pmc_" in result.name

    def test_add_file_custom_filename(self, tmp_path: Path) -> None:
        """Test adding file with custom filename."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result = ws.add_file(
            "<article>test</article>",
            "10.1234/test",
            "pmc",
            "search_001",
            is_valid=True,
            filename="custom.xml",
        )

        assert result is not None
        assert result.name == "custom.xml"

    def test_record_search(self, tmp_path: Path) -> None:
        """Test recording search."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        search_id = ws.record_search(
            config={"author": "hlavacek ws"},
            command="text-fetch europepmc fetch --author 'hlavacek ws'",
            stats={"fetched": 10, "valid": 8},
        )

        assert search_id == "search_001"

        stats = ws.get_statistics()
        assert stats["total_searches"] == 1

    def test_record_multiple_searches(self, tmp_path: Path) -> None:
        """Test recording multiple searches."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        id1 = ws.record_search({"author": "a"}, "cmd1", {"fetched": 5})
        id2 = ws.record_search({"author": "b"}, "cmd2", {"fetched": 10})
        id3 = ws.record_search({"author": "c"}, "cmd3", {"fetched": 15})

        assert id1 == "search_001"
        assert id2 == "search_002"
        assert id3 == "search_003"

    def test_get_searches(self, tmp_path: Path) -> None:
        """Test getting search records."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        ws.record_search({"author": "a"}, "cmd1", {"fetched": 5})
        ws.record_search({"author": "b"}, "cmd2", {"fetched": 10})

        searches = ws.get_searches()

        assert len(searches) == 2
        # Newest first
        assert searches[0].id == "search_002"
        assert searches[1].id == "search_001"

    def test_get_statistics(self, tmp_path: Path) -> None:
        """Test getting workspace statistics."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path, name="Test Corpus")

        ws.add_file("<article/>", "10.1234/test1", "pmc", "s1", True)
        ws.add_file("<article/>", "10.1234/test2", "pmc", "s1", False)
        ws.record_search({}, "cmd", {"fetched": 2})

        stats = ws.get_statistics()

        assert stats["name"] == "Test Corpus"
        assert stats["total_searches"] == 1
        assert stats["total_valid"] == 1
        assert stats["total_incomplete"] == 1
        assert stats["unique_dois"] == 2

    def test_clear_full(self, tmp_path: Path) -> None:
        """Test clearing workspace completely."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        ws.add_file("<article/>", "10.1234/test", "pmc", "s1", True)
        ws.record_search({}, "cmd", {"fetched": 1})

        ws.clear(keep_history=False)

        stats = ws.get_statistics()
        assert stats["total_valid"] == 0
        assert stats["total_searches"] == 0
        assert stats["unique_dois"] == 0

    def test_clear_keep_history(self, tmp_path: Path) -> None:
        """Test clearing workspace while keeping history."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        ws.add_file("<article/>", "10.1234/test", "pmc", "s1", True)
        ws.record_search({}, "cmd", {"fetched": 1})

        ws.clear(keep_history=True)

        stats = ws.get_statistics()
        assert stats["total_valid"] == 0
        assert stats["total_searches"] == 1  # History preserved
        assert stats["unique_dois"] == 0

    @pytest.mark.parametrize("keep_history", [False, True])
    def test_clear_forgets_update_dates_and_unfinished_fetches(
        self, tmp_path: Path, keep_history: bool
    ) -> None:
        """A cleared workspace refills in full with --update or --resume (#23).

        The update dates, checkpoints and expansion plan describe files that
        are gone, so they go too, even when the search history is kept.
        """
        from text_fetch.checkpoint import FetchCheckpoint, get_checkpoint_path

        ws = Workspace.init(tmp_path / "corpus")
        ws.add_file("<article/>", "10.1234/test", "pmc", "s1", True)
        ws.record_search({"source": "pmc", "query": "x"}, "cmd", {"fetched": 1})
        ws.update_source_record("pmc", 1)
        ws.update_source_record("europepmc", 1)
        for name in ("pmc", "europepmc-seeds", "europepmc-expanded"):
            checkpoint = FetchCheckpoint.create({"query": "x"}, name, 2, ws.path)
            checkpoint.save(get_checkpoint_path(ws.path, name))
        # Written by versions before each source had its own checkpoint
        (ws.meta_dir / "checkpoint.json").write_text("{}")
        (ws.path / ".expansion_plan.json").write_text("{}")

        ws.clear(keep_history=keep_history)

        reloaded = Workspace.load(ws.path)
        assert reloaded.manifest.source_records == {}
        assert reloaded.get_last_fetch_date("pmc") is None
        assert not list(ws.meta_dir.glob("checkpoint*.json"))
        assert not (ws.path / ".expansion_plan.json").exists()
        assert len(reloaded.get_searches()) == (1 if keep_history else 0)
        assert (ws.meta_dir / "workspace.json").exists()

    def test_build_tarball(self, tmp_path: Path) -> None:
        """Test building tarball from workspace."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        # Add some files
        ws.add_file("<article>1</article>", "10.1234/test1", "pmc", "s1", True)
        ws.add_file("<article>2</article>", "10.1234/test2", "pmc", "s1", True)
        ws.add_file("<article>3</article>", "10.1234/test3", "pmc", "s1", False)

        tarball_path = tmp_path / "output.tar.gz"
        stats = ws.build_tarball(tarball_path, include_incomplete=False)

        assert tarball_path.exists()
        assert stats["files_included"] == 2
        assert stats["valid_count"] == 2
        assert stats["bytes"] > 0

    def test_build_tarball_include_incomplete(self, tmp_path: Path) -> None:
        """Test building tarball including incomplete files."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        ws.add_file("<article>1</article>", "10.1234/test1", "pmc", "s1", True)
        ws.add_file("<article>2</article>", "10.1234/test2", "pmc", "s1", False)

        tarball_path = tmp_path / "output.tar.gz"
        stats = ws.build_tarball(tarball_path, include_incomplete=True)

        assert stats["files_included"] == 2
        assert stats["valid_count"] == 1
        assert stats["incomplete_count"] == 1


class TestRemoveEarlierPdfArticles:
    """A PDF's earlier article goes once another article owns its new DOI."""

    @staticmethod
    def _workspace(tmp_path: Path, valid: bool = True) -> Workspace:
        ws = Workspace.init(tmp_path)
        ws.add_file("<pmc/>", "10.1/pmc", "pmc", "s", True, "PMC1.xml")
        # What an earlier extraction of the PDF saved, under another DOI.
        ws.add_file(
            "<old/>", "10.1/old", "pdf", "s", valid, "abc.jats.xml", pdf_sha1="abc"
        )
        return ws

    @staticmethod
    def _state(path: Path) -> tuple:
        ws = Workspace.load(path)
        stats = ws.manifest.statistics
        indexed = {}
        for doi in ws.doi_index:
            entry = ws.doi_index.get(doi)
            assert entry is not None
            indexed[doi] = entry["file"]
        return (
            sorted(p.relative_to(path).as_posix() for p in path.glob("*/*.xml")),
            indexed,
            {k: stats[k] for k in ("total_valid", "total_incomplete", "unique_dois")},
        )

    @pytest.mark.parametrize("valid", [True, False], ids=["valid", "incomplete"])
    def test_removes_the_article_its_doi_and_its_count(
        self, tmp_path: Path, valid: bool
    ) -> None:
        ws = self._workspace(tmp_path, valid)
        folder = "valid" if valid else "incomplete"
        removed = ws.remove_earlier_pdf_articles(
            "10.1/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
        )
        assert removed == [tmp_path.resolve() / folder / "abc.jats.xml"]
        assert self._state(tmp_path) == (
            ["valid/PMC1.xml"],
            {"10.1/pmc": "valid/PMC1.xml"},
            {"total_valid": 1, "total_incomplete": 0, "unique_dois": 1},
        )

    def test_an_article_this_run_saved_is_not_earlier(self, tmp_path: Path) -> None:
        """An identical copy of the PDF saved it in this run: it stays."""
        ws = self._workspace(tmp_path)
        article = ws.valid_dir / "abc.jats.xml"
        identity = file_identity(article)
        assert identity is not None
        current = {identity}
        owner = ws.valid_dir / "PMC1.xml"
        assert ws.earlier_pdf_articles("10.1/pmc", "abc.jats.xml", current) == []
        assert (
            ws.remove_earlier_pdf_articles("10.1/pmc", "abc.jats.xml", owner, current)
            == []
        )
        assert article.read_text() == "<old/>"
        assert ws.has_doi("10.1/old")

    def test_removal_inside_a_batch_is_published_when_it_ends(
        self, tmp_path: Path
    ) -> None:
        ws = self._workspace(tmp_path)
        with ws.batch_articles():
            ws.remove_earlier_pdf_articles(
                "10.1/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
            )
            assert not ws.has_doi("10.1/old")
        snapshot = json.loads((ws.meta_dir / ws.DOI_INDEX_FILE).read_text())
        assert set(snapshot) == {"10.1/pmc"}
        assert not (ws.meta_dir / "pending-articles.json").exists()

    @pytest.mark.parametrize(
        "case", ["doi-free", "doi-is-this-pdfs", "owner-missing", "other-owner"]
    )
    def test_keeps_the_article_unless_the_given_owner_still_owns_the_doi(
        self, tmp_path: Path, case: str
    ) -> None:
        ws = self._workspace(tmp_path)
        doi = {"doi-free": "10.1/free", "doi-is-this-pdfs": "10.1/old"}.get(
            case, "10.1/pmc"
        )
        owner = ws.valid_dir / "PMC1.xml"
        if case == "doi-is-this-pdfs":
            owner = ws.valid_dir / "abc.jats.xml"
        if case == "owner-missing":
            owner.unlink()
        if case == "other-owner":
            owner = ws.add_file("<other/>", "10.1/other", "pmc", "s", True, "PMC2.xml")
        before = self._state(tmp_path)
        assert ws.remove_earlier_pdf_articles(doi, "abc.jats.xml", owner) == []
        assert self._state(tmp_path) == before
        assert (ws.valid_dir / "abc.jats.xml").read_text() == "<old/>"

    def test_owner_is_checked_again_under_the_write_lock(self, tmp_path: Path) -> None:
        """Another process can free the DOI after this one last read the index."""
        stale = self._workspace(tmp_path)
        owner = stale.doi_owner_file("10.1/pmc")
        assert owner == stale.valid_dir / "PMC1.xml"
        other = Workspace.load(tmp_path)
        other.add_file("<new/>", "10.1/new", "pmc", "s", True, "PMC1.xml")
        assert (
            stale.remove_earlier_pdf_articles("10.1/pmc", "abc.jats.xml", owner) == []
        )
        assert (stale.valid_dir / "abc.jats.xml").is_file()

    def test_refuses_an_article_linked_out_of_its_folder(self, tmp_path: Path) -> None:
        """Nothing is journaled, so the workspace still opens."""
        ws = self._workspace(tmp_path / "ws")
        article = ws.valid_dir / "abc.jats.xml"
        elsewhere = tmp_path / "elsewhere.xml"
        article.rename(elsewhere)
        try:
            article.symlink_to(elsewhere)
        except OSError:
            pytest.skip("symbolic links aren't available")
        before = self._state(tmp_path / "ws")
        with pytest.raises(WorkspaceError, match="leaves the workspace"):
            ws.remove_earlier_pdf_articles(
                "10.1/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
            )
        assert not ws._publication_path.exists()
        assert self._state(tmp_path / "ws") == before
        assert elsewhere.read_text() == "<old/>"

    def test_earlier_articles_survive_an_owner_removed_meanwhile(
        self, tmp_path: Path
    ) -> None:
        """Another run removes the owner's file between lookup and comparison."""
        ws = self._workspace(tmp_path)
        gone = ws.valid_dir / "PMC1.xml"
        gone.unlink()
        with patch.object(Workspace, "doi_owner_file", return_value=gone):
            assert ws.earlier_pdf_articles("10.1/pmc", "abc.jats.xml") == [
                ws.valid_dir / "abc.jats.xml"
            ]


# =============================================================================
# Integration Tests
# =============================================================================


class TestWorkspaceIntegration:
    """Integration tests for workspace functionality."""

    def test_cross_search_deduplication(self, tmp_path: Path) -> None:
        """Test DOI deduplication across multiple searches."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        # First search adds papers
        ws.add_file("<a>1</a>", "10.1234/paper1", "pmc", "search_001", True)
        ws.add_file("<a>2</a>", "10.1234/paper2", "pmc", "search_001", True)
        ws.add_file("<a>3</a>", "10.1234/paper3", "pmc", "search_001", True)
        ws.record_search(
            {"author": "hlavacek ws"},
            "text-fetch europepmc fetch --author 'hlavacek ws'",
            {"fetched": 3, "valid": 3},
        )

        # Second search - paper2 is duplicate, paper4 is new
        result1 = ws.add_file("<a>2</a>", "10.1234/paper2", "pmc", "search_002", True)
        result2 = ws.add_file("<a>4</a>", "10.1234/paper4", "pmc", "search_002", True)
        ws.record_search(
            {"author": "perelson as"},
            "text-fetch europepmc fetch --author 'perelson as'",
            {"fetched": 1, "valid": 1, "duplicates_skipped": 1},
        )

        assert result1 is None  # Duplicate skipped
        assert result2 is not None  # New paper added

        stats = ws.get_statistics()
        assert stats["total_valid"] == 4
        assert stats["unique_dois"] == 4
        assert stats["duplicates_skipped"] == 1
        assert stats["total_searches"] == 2

    def test_workspace_persistence(self, tmp_path: Path) -> None:
        """Test workspace data persists across sessions."""
        ws_path = tmp_path / "corpus"

        # Session 1: Create and populate
        ws1 = Workspace.init(ws_path, name="Persistent Corpus")
        ws1.add_file("<a>1</a>", "10.1234/test", "pmc", "search_001", True)
        ws1.record_search(
            {"author": "test"},
            "text-fetch test",
            {"fetched": 1, "valid": 1},
        )

        # Session 2: Load and verify
        ws2 = Workspace.load(ws_path)
        assert ws2.manifest.name == "Persistent Corpus"
        assert ws2.has_doi("10.1234/test")

        stats = ws2.get_statistics()
        assert stats["total_valid"] == 1
        assert stats["total_searches"] == 1

    def test_filename_from_doi(self, tmp_path: Path) -> None:
        """Test filename generation from DOI."""
        ws_path = tmp_path / "corpus"
        ws = Workspace.init(ws_path)

        result = ws.add_file(
            "<article/>",
            "10.1101/2024.01.15.123456",
            "biorxiv",
            "search_001",
            True,
        )

        assert result is not None
        # DOI slashes should be replaced
        assert "10.1101_2024.01.15.123456" in result.name
        assert result.name.startswith("biorxiv_")


# =============================================================================
# CLI Integration Tests
# =============================================================================


class TestWorkspaceCLI:
    """CLI integration tests for workspace commands."""

    def test_workspace_init_cli(self, tmp_path: Path) -> None:
        """Test workspace init CLI command."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "my-corpus"

        result = runner.invoke(cli, ["workspace", "init", str(ws_path)])

        assert result.exit_code == 0
        assert "Initialized workspace" in result.output
        assert (ws_path / ".text-fetch").exists()

    def test_workspace_init_with_name_cli(self, tmp_path: Path) -> None:
        """Test workspace init with custom name."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        result = runner.invoke(
            cli,
            ["workspace", "init", str(ws_path), "--name", "My Research Corpus"],
        )

        assert result.exit_code == 0
        assert "My Research Corpus" in result.output

    def test_workspace_init_already_exists_cli(self, tmp_path: Path) -> None:
        """Test workspace init error when already exists."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        # First init succeeds
        runner.invoke(cli, ["workspace", "init", str(ws_path)])

        # Second init fails
        result = runner.invoke(cli, ["workspace", "init", str(ws_path)])

        assert result.exit_code != 0
        assert "already exists" in result.output

    def test_workspace_status_cli(self, tmp_path: Path) -> None:
        """Test workspace status CLI command."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        # Initialize workspace
        Workspace.init(ws_path, name="Test Status Corpus")

        result = runner.invoke(cli, ["workspace", "status", str(ws_path)])

        assert result.exit_code == 0
        assert "Test Status Corpus" in result.output
        assert "Statistics:" in result.output
        assert "Searches:" in result.output

    def test_workspace_status_not_workspace_cli(self, tmp_path: Path) -> None:
        """Test workspace status on non-workspace."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()

        result = runner.invoke(cli, ["workspace", "status", str(tmp_path)])

        assert result.exit_code != 0
        assert "Not a workspace" in result.output

    def test_workspace_list_searches_empty_cli(self, tmp_path: Path) -> None:
        """Test list-searches on empty workspace."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        Workspace.init(ws_path)

        result = runner.invoke(cli, ["workspace", "list-searches", str(ws_path)])

        assert result.exit_code == 0
        assert "No searches recorded" in result.output

    def test_workspace_list_searches_with_data_cli(self, tmp_path: Path) -> None:
        """Test list-searches with search history."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        ws = Workspace.init(ws_path)
        ws.record_search(
            {"author": "test"},
            "text-fetch test",
            {"fetched": 10, "valid": 8},
        )

        result = runner.invoke(cli, ["workspace", "list-searches", str(ws_path)])

        assert result.exit_code == 0
        assert "search_001" in result.output
        assert "text-fetch test" in result.output

    def test_workspace_build_cli(self, tmp_path: Path) -> None:
        """Test workspace build CLI command."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        # Create workspace with files
        ws = Workspace.init(ws_path, name="build-test")
        ws.add_file("<a>1</a>", "10.1234/test1", "pmc", "s1", True)
        ws.add_file("<a>2</a>", "10.1234/test2", "pmc", "s1", True)

        result = runner.invoke(cli, ["workspace", "build", str(ws_path)])

        assert result.exit_code == 0
        assert "Created tarball" in result.output
        assert "Files included: 2" in result.output

    def test_workspace_build_custom_name_cli(self, tmp_path: Path) -> None:
        """Test workspace build with custom tarball name."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        ws = Workspace.init(ws_path)
        ws.add_file("<a>1</a>", "10.1234/test", "pmc", "s1", True)

        result = runner.invoke(
            cli,
            ["workspace", "build", str(ws_path), "--tarball", "custom.tar.gz"],
        )

        assert result.exit_code == 0
        assert (ws_path / "custom.tar.gz").exists()

    def test_workspace_clear_with_force_cli(self, tmp_path: Path) -> None:
        """Test workspace clear with --force flag."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        ws = Workspace.init(ws_path)
        ws.add_file("<a>1</a>", "10.1234/test", "pmc", "s1", True)
        ws.record_search({}, "cmd", {"fetched": 1})

        result = runner.invoke(cli, ["workspace", "clear", str(ws_path), "--force"])

        assert result.exit_code == 0
        assert "Cleared workspace" in result.output

        # Verify cleared
        ws_reloaded = Workspace.load(ws_path)
        assert ws_reloaded.get_statistics()["total_valid"] == 0
        assert ws_reloaded.get_statistics()["total_searches"] == 0

    def test_workspace_clear_keep_history_cli(self, tmp_path: Path) -> None:
        """Test workspace clear with --keep-history flag."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        ws_path = tmp_path / "corpus"

        ws = Workspace.init(ws_path)
        ws.add_file("<a>1</a>", "10.1234/test", "pmc", "s1", True)
        ws.record_search({}, "cmd", {"fetched": 1})

        result = runner.invoke(
            cli, ["workspace", "clear", str(ws_path), "--force", "--keep-history"]
        )

        assert result.exit_code == 0
        assert "Search history preserved" in result.output

        # Verify history preserved
        ws_reloaded = Workspace.load(ws_path)
        assert ws_reloaded.get_statistics()["total_valid"] == 0
        assert ws_reloaded.get_statistics()["total_searches"] == 1


_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_JATS = (
    "<pmc-articleset><article><front><article-meta><title-group>"
    "<article-title>T</article-title></title-group></article-meta>"
    "</front></article></pmc-articleset>"
)


class _EuropePMC:
    """Mocked Europe PMC search and NCBI download.

    A search finds the papers listed in ``found``.
    """

    def __init__(self, requests_mock) -> None:
        from urllib.parse import parse_qs, urlsplit

        self.found = ["PMC1"]
        self.fail: set[str] = set()  # PMCIDs whose download fails
        self.queries: list[str] = []
        self.downloads: list[str] = []

        def search(request, context):
            self.queries.append(parse_qs(urlsplit(request.url).query)["query"][0])
            hits = [
                {"id": p[3:], "source": "MED", "pmcid": p, "doi": f"10.1/{p}"}
                for p in self.found
            ]
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        def efetch(request, context):
            pmcid = "PMC" + request.qs["id"][0]
            if pmcid in self.fail:
                context.status_code = 403
                return ""
            self.downloads.append(pmcid)
            return _JATS

        requests_mock.get(_EPMC_SEARCH, json=search)
        requests_mock.get(_EFETCH, text=efetch)


class TestWorkspaceUpdateCLI:
    """`text-fetch workspace update` re-runs each source's last search (#14)."""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path: Path, monkeypatch, no_rate_limit) -> None:
        """Keep the user's text-fetch.toml and working directory out of it."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)

    @staticmethod
    def _invoke(*args: str):
        from click.testing import CliRunner

        from text_fetch.cli import cli

        return CliRunner().invoke(cli, list(args))

    def _update(self, ws_path: Path, *options: str):
        return self._invoke("workspace", "update", str(ws_path), *options)

    def test_update_repeats_distinct_queries_with_their_own_dates(
        self, tmp_path, requests_mock, set_update_date
    ):
        epmc = _EuropePMC(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        for query, day in [("alpha", "2025-06-10"), ("beta", "2025-06-20")]:
            set_update_date(ws, "europepmc", day, {"query": query})
            ws.record_search({"source": "europepmc", "query": query}, "fetch", {})
        ws.record_search(
            {"source": "europepmc", "query": "alpha"}, "fetch --update", {}
        )
        ws.record_search({"source": "europepmc", "pmcids": ["PMC1"]}, "fetch by ID", {})

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert sorted(epmc.queries) == [
            "(alpha) AND FT_CDATE:[2025-06-03 TO *]",
            "(beta) AND FT_CDATE:[2025-06-13 TO *]",
            "PMCID:(PMC1)",
        ]
        assert epmc.downloads == ["PMC1"]

    def test_update_keeps_date_until_all_matches_fit(
        self, tmp_path, requests_mock, set_update_date
    ):
        from text_fetch.europepmc import fetch_europepmc

        epmc = _EuropePMC(requests_mock)
        epmc.found = ["PMC1", "PMC2"]
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", {"query": "x"})
        options = dict(query="x", email="a@b.org", workspace=ws, update=True)

        first = fetch_europepmc(**options, max_results=1)
        assert first["articles_found"] == 1
        assert ws.get_last_fetch_date("europepmc") == "2025-06-01"
        assert epmc.downloads == ["PMC1"]

        second = fetch_europepmc(**options, max_results=2)
        assert second["articles_found"] == 2
        assert epmc.queries == [
            "(x) AND FT_CDATE:[2025-05-25 TO *]",
            "PMCID:(PMC1)",
            "(x) AND FT_CDATE:[2025-05-25 TO *]",
        ]
        assert epmc.downloads == ["PMC1", "PMC2"]
        assert ws.get_last_fetch_date("europepmc") > "2025-06-01"

    def test_updates_a_workspace_built_by_fetch(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """The unified search is re-run from its record, with the update date."""
        epmc = _EuropePMC(requests_mock)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "smith j", "sources": ["europepmc"]}))
        ws_path = tmp_path / "ws"
        first = self._invoke(
            "fetch",
            "--config-file",
            str(config),
            "--workspace",
            str(ws_path),
            "--out",
            str(tmp_path / "out"),
            "--email",
            "a@b.org",
        )
        assert first.exit_code == 0, first.output
        since = (datetime.now(UTC).date() - timedelta(days=7)).isoformat()
        query = SearchConfig.from_json(config).to_europepmc_query()
        # The record holds the search, so the file isn't needed
        config.unlink()
        epmc.found = ["PMC1", "PMC2"]

        result = self._update(ws_path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert epmc.queries[-1] == f"({query}) AND FT_CDATE:[{since} TO *]"
        assert epmc.downloads == ["PMC1", "PMC2"]
        assert "europepmc: 1 new" in result.output

    def test_update_after_clear_repeats_the_whole_search(
        self, tmp_path: Path, requests_mock
    ) -> None:
        """A cleared workspace keeps its searches but not their dates (#23)."""
        epmc = _EuropePMC(requests_mock)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "smith j", "sources": ["europepmc"]}))
        ws_path = tmp_path / "ws"
        first = self._invoke(
            "fetch",
            "--config-file",
            str(config),
            "--workspace",
            str(ws_path),
            "--out",
            str(tmp_path / "out"),
            "--email",
            "a@b.org",
        )
        assert first.exit_code == 0, first.output
        cleared = self._invoke(
            "workspace", "clear", str(ws_path), "--force", "--keep-history"
        )
        assert cleared.exit_code == 0, cleared.output

        result = self._update(ws_path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        query = SearchConfig.from_json(config).to_europepmc_query()
        assert epmc.queries == [query, query]
        assert epmc.downloads == ["PMC1", "PMC1"]
        assert (ws_path / "valid" / "PMC1.xml").exists()

    def test_older_fetch_record_uses_its_config_file(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """A record written before the search was saved in it names the file."""
        epmc = _EuropePMC(requests_mock)
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "smith j", "sources": ["europepmc"]}))
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01")
        ws.record_search(
            {"source": "unified", "config_file": str(config), "sources": ["europepmc"]},
            "text-fetch fetch",
            {},
        )

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        query = SearchConfig.from_json(config).to_europepmc_query()
        assert epmc.queries == [
            query
        ]  # Legacy source-wide date has no search identity.
        assert epmc.downloads == ["PMC1"]

    def test_europepmc_search_downloads_with_the_email(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """Europe PMC full text comes from NCBI, which needs the email."""
        epmc = _EuropePMC(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(
            ws,
            "europepmc",
            "2025-06-01",
            {
                "query": 'AUTH:"smith j" AND FIRST_PDATE:[2020-01-01 TO *] AND OPEN_ACCESS:Y AND HAS_FT:Y'
            },
        )
        search = {
            "source": "europepmc",
            "query": None,
            "author": "smith j",
            "keywords": None,
            "date_from": "2020-01-01",
            "date_to": None,
            "pmcids": None,
            "max_results": 100,
            "open_access_only": True,
        }
        ws.record_search(search, "text-fetch europepmc fetch", {})

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert epmc.queries == [
            '(AUTH:"smith j" AND FIRST_PDATE:[2020-01-01 TO *] AND OPEN_ACCESS:Y '
            "AND HAS_FT:Y) AND FT_CDATE:[2025-05-25 TO *]"
        ]
        assert epmc.downloads == ["PMC1"]

    def test_a_fetch_by_id_is_not_the_search_to_update(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """A later fetch of a PMC ID list doesn't replace the search.

        Re-running it without its IDs would search all of Europe PMC.
        """
        epmc = _EuropePMC(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", {"query": "x"})
        ws.record_search({"source": "europepmc", "query": "x"}, "cmd", {})
        ws.record_search(
            {"source": "europepmc", "query": None, "pmcids": ["PMC5"]}, "cmd", {}
        )

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert epmc.queries == ["(x) AND FT_CDATE:[2025-05-25 TO *]"]

    def test_workspace_update_repeats_direct_expansion(
        self, tmp_path: Path, expansion_apis
    ) -> None:
        apis = expansion_apis()
        ws = Workspace.init(tmp_path / "ws")
        ws.record_search(
            {"source": "europepmc", "query": "x", "expand_references": True},
            "text-fetch europepmc fetch",
            {},
        )

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert apis.downloads == ["PMC1", "PMC11", "PMC12"]
        assert Workspace.load(ws.path).get_last_fetch_date("europepmc") is not None

    def test_fetch_record_without_its_search_is_skipped(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """A record of `fetch --from-tarball` by an older version can't be
        repeated, so an older search for the source is used instead."""
        epmc = _EuropePMC(requests_mock)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", {"query": "x"})
        ws.record_search({"source": "europepmc", "query": "x"}, "cmd", {})
        ws.record_search(
            {"source": "unified", "config_file": None, "sources": ["europepmc"]},
            "text-fetch fetch --from-tarball corpus.tar.gz",
            {},
        )

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        assert epmc.queries == ["(x) AND FT_CDATE:[2025-05-25 TO *]"]

    def test_pmc_search_from_a_config_file(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """`text-fetch pmc fetch --config-file` records the file, not a query."""
        from urllib.parse import parse_qs, urlsplit

        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "smith j"}))
        esearch = requests_mock.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            json={"esearchresult": {"count": "0", "idlist": []}},
        )
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "pmc", "2025-06-01")
        ws.record_search(
            {"source": "pmc", "query": None, "config_file": str(config)}, "cmd", {}
        )

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 0, result.output
        term = parse_qs(urlsplit(esearch.last_request.url).query)["term"]
        assert term == [SearchConfig.from_json(config).to_pubmed_query()]

    @pytest.mark.parametrize("by", ["config-file", "categories"])
    def test_arxiv_search_from_a_config_file_or_categories(
        self, tmp_path: Path, requests_mock, by: str
    ) -> None:
        """The arXiv search is re-run as `text-fetch arxiv fetch` ran it."""
        from urllib.parse import parse_qs, urlsplit

        from text_fetch.arxiv import ArxivClient

        requests_mock.get("http://grobid.test/api/isalive", text="true")
        search = requests_mock.get(
            ArxivClient.BASE_URL, text='<feed xmlns="http://www.w3.org/2005/Atom"/>'
        )
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"arxiv_categories": ["q-bio.MN"]}))
        options = (
            ["--config-file", str(config)]
            if by == "config-file"
            else ["--categories", "q-bio.MN"]
        )
        ws_path = tmp_path / "ws"
        grobid = ["--grobid-url", "http://grobid.test"]
        first = self._invoke(
            "arxiv",
            "fetch",
            *options,
            "--out",
            str(tmp_path / "out"),
            "--workspace",
            str(ws_path),
            *grobid,
        )
        assert first.exit_code == 0, first.output
        since = (datetime.now(UTC).date() - timedelta(days=7)).isoformat()
        query = SearchConfig.from_json(config).to_arxiv_query()
        # The record holds the search, so the file isn't needed
        config.unlink()

        result = self._update(ws_path, *grobid)

        assert result.exit_code == 0, result.output
        sent = parse_qs(urlsplit(search.last_request.url).query)["search_query"]
        assert since is not None
        date = since.replace("-", "")
        assert sent == [f"({query}) AND submittedDate:[{date}0000 TO 300012312359]"]

    def test_fails_when_no_source_is_updated(
        self, tmp_path: Path, set_update_date
    ) -> None:
        """Skipping every source is not a successful update."""
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01")

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 1, result.output
        assert "europepmc: skipped" in result.output
        assert "No source was updated" in result.output

    def test_fails_when_a_source_fails(
        self, tmp_path: Path, requests_mock, set_update_date
    ) -> None:
        """A failed search fails the update and keeps the update date."""
        requests_mock.get(_EPMC_SEARCH, status_code=500)
        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "europepmc", "2025-06-01", {"query": "x"})
        ws.record_search({"source": "europepmc", "query": "x"}, "cmd", {})

        result = self._update(ws.path, "--email", "a@b.org")

        assert result.exit_code == 1, result.output
        assert "europepmc: error" in result.output
        assert Workspace.load(ws.path).get_last_fetch_date("europepmc") == (
            "2025-06-01"
        )


class TestClearThenRefill:
    """After `workspace clear`, --resume doesn't skip the removed papers (#23).

    The checkpoint of the unfinished fetch lists papers whose files are gone.
    """

    def test_resumed_update_after_clear_fetches_everything_again(
        self, tmp_path: Path, requests_mock, monkeypatch, no_rate_limit
    ) -> None:
        from click.testing import CliRunner

        from text_fetch.cli import cli

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        epmc = _EuropePMC(requests_mock)
        epmc.found = ["PMC1", "PMC2"]
        epmc.fail = {"PMC2"}
        config = tmp_path / "search.json"
        config.write_text(json.dumps({"author": "smith j", "sources": ["europepmc"]}))
        ws_path = tmp_path / "ws"
        fetch = [
            "fetch",
            "--config-file",
            str(config),
            "--workspace",
            str(ws_path),
            "--out",
            str(tmp_path / "out"),
            "--email",
            "a@b.org",
            "--update",
            "--resume",
        ]
        runner = CliRunner()
        runner.invoke(cli, fetch)
        # PMC2 failed, so its checkpoint lists PMC1 as done
        assert list((ws_path / ".text-fetch").glob("checkpoint-*.json"))
        cleared = runner.invoke(cli, ["workspace", "clear", str(ws_path), "--force"])
        assert cleared.exit_code == 0, cleared.output
        epmc.fail.clear()
        epmc.downloads.clear()

        result = runner.invoke(cli, fetch)

        assert result.exit_code == 0, result.output
        query = SearchConfig.from_json(config).to_europepmc_query()
        assert epmc.queries == [query, query]
        assert epmc.downloads == ["PMC1", "PMC2"]
        valid = sorted(p.name for p in (ws_path / "valid").iterdir())
        assert valid == ["PMC1.xml", "PMC2.xml"]


# =============================================================================
# From-Tarball Tests
# =============================================================================


class TestFromTarball:
    """Tests for --from-tarball reproducibility feature."""

    def test_extract_config_from_tarball(self, tmp_path: Path) -> None:
        """Test extracting search config from tarball."""
        from text_fetch.common import (
            create_jats_tarball,
            embed_provenance,
            extract_search_config_from_tarball,
        )

        # Create output directory with valid files
        output_dir = tmp_path / "output"
        valid_dir = output_dir / "valid"
        valid_dir.mkdir(parents=True)
        (valid_dir / "test.xml").write_text("<article/>")

        # Create tarball
        tarball_path = tmp_path / "test.tar.gz"
        create_jats_tarball(output_dir, tarball_path)

        # Embed provenance with search config
        search_config = {
            "author": "hlavacek ws",
            "sources": ["europepmc", "pmc"],
            "max_results_per_source": 100,
        }
        provenance = {"test": True}
        embed_provenance(tarball_path, search_config, provenance)

        # Extract and verify
        extracted = extract_search_config_from_tarball(tarball_path)
        assert extracted is not None
        assert extracted["author"] == "hlavacek ws"
        assert extracted["sources"] == ["europepmc", "pmc"]

    def test_extract_config_from_tarball_no_config(self, tmp_path: Path) -> None:
        """Test extracting from tarball without embedded config."""
        from text_fetch.common import (
            create_jats_tarball,
            extract_search_config_from_tarball,
        )

        # Create output directory
        output_dir = tmp_path / "output"
        valid_dir = output_dir / "valid"
        valid_dir.mkdir(parents=True)
        (valid_dir / "test.xml").write_text("<article/>")

        # Create tarball without embedding provenance
        tarball_path = tmp_path / "test.tar.gz"
        create_jats_tarball(output_dir, tarball_path)

        # Extract should return None
        extracted = extract_search_config_from_tarball(tarball_path)
        assert extracted is None

    def test_fetch_from_tarball_cli_requires_option(self, tmp_path: Path) -> None:
        """Test that fetch requires --config-file, --from-tarball or --from-plan."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["fetch", "--out", str(tmp_path)])

        # A usage error, naming each input option; checked one by one so that
        # adding another input option doesn't break the test.
        assert result.exit_code == 2
        for option in ("--config-file", "--from-tarball", "--from-plan"):
            assert option in result.output

    def test_fetch_from_tarball_cli_mutually_exclusive(self, tmp_path: Path) -> None:
        """Test that config-file and from-tarball are mutually exclusive."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()

        # Create a dummy config and tarball
        config_file = tmp_path / "config.json"
        config_file.write_text('{"author": "test"}')

        tarball = tmp_path / "test.tar.gz"
        tarball.touch()

        result = runner.invoke(
            cli,
            [
                "fetch",
                "--config-file",
                str(config_file),
                "--from-tarball",
                str(tarball),
                "--out",
                str(tmp_path / "output"),
            ],
        )

        assert result.exit_code != 0
        assert "Cannot use both --config-file and --from-tarball" in result.output

    def test_fetch_from_tarball_cli_no_config_in_tarball(self, tmp_path: Path) -> None:
        """Test error when tarball has no embedded config."""
        from click.testing import CliRunner

        from text_fetch.cli import cli
        from text_fetch.common import create_jats_tarball

        runner = CliRunner()

        # Create tarball without config
        output_dir = tmp_path / "output"
        valid_dir = output_dir / "valid"
        valid_dir.mkdir(parents=True)
        (valid_dir / "test.xml").write_text("<article/>")

        tarball_path = tmp_path / "test.tar.gz"
        create_jats_tarball(output_dir, tarball_path)

        result = runner.invoke(
            cli,
            [
                "fetch",
                "--from-tarball",
                str(tarball_path),
                "--out",
                str(tmp_path / "new_output"),
            ],
        )

        assert result.exit_code != 0
        assert "No search config found in tarball" in result.output


# =============================================================================
# PDF Batch with Workspace Tests
# =============================================================================


class TestPDFBatchWorkspaceCLI:
    """Tests for pdf batch --workspace CLI option."""

    def test_pdf_batch_workspace_option_accepted(self, tmp_path: Path) -> None:
        """Test that --workspace option is accepted by pdf batch."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()

        # Create workspace
        ws_path = tmp_path / "corpus"
        Workspace.init(ws_path)

        # Create PDF directory (empty for this test)
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()

        result = runner.invoke(
            cli,
            [
                "pdf",
                "batch",
                "--dir",
                str(pdf_dir),
                "--out",
                str(tmp_path / "output"),
                "--workspace",
                str(ws_path),
            ],
        )

        # Should succeed but find no PDFs
        assert result.exit_code == 0
        assert "No PDF files found" in result.output

    def test_pdf_batch_with_workspace_shows_workspace_path(
        self, tmp_path: Path
    ) -> None:
        """Test that pdf batch shows workspace path when --workspace used."""
        from click.testing import CliRunner

        from text_fetch.cli import cli

        runner = CliRunner()

        # Create workspace
        ws_path = tmp_path / "corpus"
        Workspace.init(ws_path)

        # Create PDF directory with no PDFs
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()

        result = runner.invoke(
            cli,
            [
                "pdf",
                "batch",
                "--dir",
                str(pdf_dir),
                "--out",
                str(tmp_path / "output"),
                "--workspace",
                str(ws_path),
            ],
        )

        assert result.exit_code == 0
