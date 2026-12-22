"""Tests for checkpoint system."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from text_fetch.checkpoint import (
    CheckpointError,
    FetchCheckpoint,
    clear_checkpoint,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
)


class TestFetchCheckpoint:
    """Tests for FetchCheckpoint dataclass."""

    def test_create_checkpoint(self) -> None:
        """Test creating a new checkpoint."""
        config = {"source": "europepmc", "query": "test"}
        checkpoint = FetchCheckpoint.create(
            config=config,
            source="europepmc",
            total_expected=100,
            output_path="/tmp/output",
        )

        assert checkpoint.checkpoint_id  # UUID is set
        assert checkpoint.config_hash  # Hash is computed
        assert checkpoint.source == "europepmc"
        assert checkpoint.total_expected == 100
        assert checkpoint.completed == []
        assert checkpoint.failed == []
        assert checkpoint.config == config
        assert checkpoint.output_path == "/tmp/output"
        assert checkpoint.started  # Timestamp is set
        assert checkpoint.last_update  # Timestamp is set

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Test saving and loading checkpoint."""
        config = {"source": "biorxiv", "query": "covid"}
        checkpoint = FetchCheckpoint.create(
            config=config,
            source="biorxiv",
            total_expected=50,
        )

        # Mark some progress
        checkpoint.mark_complete("10.1234/paper1")
        checkpoint.mark_complete("10.1234/paper2")
        checkpoint.mark_failed("10.1234/paper3", "404 Not Found")

        # Save
        checkpoint_path = tmp_path / "checkpoint.json"
        checkpoint.save(checkpoint_path)

        assert checkpoint_path.exists()

        # Load
        loaded = FetchCheckpoint.load(checkpoint_path)

        assert loaded.checkpoint_id == checkpoint.checkpoint_id
        assert loaded.config_hash == checkpoint.config_hash
        assert loaded.source == "biorxiv"
        assert loaded.total_expected == 50
        assert loaded.completed == ["10.1234/paper1", "10.1234/paper2"]
        assert len(loaded.failed) == 1
        assert loaded.failed[0]["id"] == "10.1234/paper3"
        assert loaded.failed[0]["error"] == "404 Not Found"
        assert loaded.config == config

    def test_mark_complete(self) -> None:
        """Test marking papers as complete."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint.mark_complete("paper1")
        checkpoint.mark_complete("paper2")
        checkpoint.mark_complete("paper1")  # Duplicate should be ignored

        assert checkpoint.completed == ["paper1", "paper2"]
        assert len(checkpoint.completed) == 2

    @pytest.mark.parametrize(
        "old_failures",
        [("A", "B", "C", "D"), ("A", "B", "C", "B", "D")],
        ids=["ordered", "repeated-id"],
    )
    def test_retry_legacy_failures_and_resume(
        self, tmp_path: Path, old_failures: tuple[str, ...]
    ) -> None:
        path = get_checkpoint_path(tmp_path, "pmc")
        path.parent.mkdir()
        old = {
            "checkpoint_id": "run",
            "config_hash": "hash",
            "source": "pmc",
            "total_expected": 5,
            "started": "",
            "last_update": "",
            "config": {},
            "completed": ["done"],
            "failed": [
                {"id": paper, "error": "timeout", "stage": "metadata"}
                for paper in old_failures
            ],
        }
        path.write_text(json.dumps(old), encoding="utf-8")
        checkpoint = FetchCheckpoint.load(path)
        assert checkpoint.should_skip("done") and not checkpoint.should_skip("B")
        checkpoint.mark_failed("C", "HTTP 500")
        checkpoint.mark_complete("B")
        checkpoint.mark_complete("B")
        checkpoint.save(path)

        saved = json.loads(path.read_bytes())
        assert saved["completed"] == ["done", "B"]
        assert saved["failed"] == [
            {"id": "A", "error": "timeout", "stage": "metadata"},
            {"id": "C", "error": "HTTP 500", "stage": "metadata"},
            {"id": "D", "error": "timeout", "stage": "metadata"},
        ]
        resumed = FetchCheckpoint.load(path)
        assert resumed.should_skip("B") and not resumed.is_failed("B")
        assert resumed.is_failed("C") and not resumed.should_skip("C")

    @pytest.mark.parametrize(
        "use_constructor", [True, False], ids=["constructor", "attributes"]
    )
    def test_caller_edits_to_progress_lists(
        self, tmp_path: Path, use_constructor: bool
    ) -> None:
        if use_constructor:
            completed = ["A"]
            failed = [{"id": "B", "error": "timeout"}]
            checkpoint = FetchCheckpoint(
                "run", "hash", "pmc", 4, completed, failed, "", "", {}
            )
        else:
            checkpoint = FetchCheckpoint.create({}, "pmc", 4)
            checkpoint.mark_complete("A")
            checkpoint.mark_failed("B", "timeout")
            completed, failed = checkpoint.completed, checkpoint.failed

        completed[0] = "C"
        failed[0]["id"] = "D"
        assert checkpoint.should_skip("C") and not checkpoint.should_skip("A")
        assert checkpoint.is_failed("D") and not checkpoint.is_failed("B")
        checkpoint.mark_failed("D", "HTTP 500")
        assert failed == [{"id": "D", "error": "HTTP 500"}]
        completed.clear()
        assert not finish_checkpoint(checkpoint, tmp_path, ["C"])
        saved = FetchCheckpoint.load(get_checkpoint_path(tmp_path, "pmc"))
        assert saved.completed == [] and saved.failed == failed

    def test_resumed_membership_does_not_scan_each_id(self, tmp_path: Path) -> None:
        class PaperID(str):
            comparisons = 0
            __hash__ = str.__hash__

            def __eq__(self, other: object) -> bool:
                PaperID.comparisons += 1
                return super().__eq__(other)

        checkpoint = FetchCheckpoint.create({}, "pmc", 128)
        for i in range(64):
            checkpoint.mark_complete(f"done-{i}")
            checkpoint.mark_failed(f"failed-{i}", "timeout")
        path = tmp_path / "checkpoint.json"
        checkpoint.save(path)
        resumed = FetchCheckpoint.load(path)

        # Count string comparisons to test the lookup cost independent of timing.
        missing = PaperID("missing")
        assert not resumed.is_complete(missing) and not resumed.is_failed(missing)
        assert PaperID.comparisons < 8

    def test_mark_failed(self) -> None:
        """Test marking papers as failed."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint.mark_failed("paper1", "Error 1")
        checkpoint.mark_failed("paper2", "Error 2")
        # Update existing error
        checkpoint.mark_failed("paper1", "Updated error")

        assert len(checkpoint.failed) == 2
        # First entry should have updated error message
        paper1_entry = next(e for e in checkpoint.failed if e["id"] == "paper1")
        assert paper1_entry["error"] == "Updated error"

    def test_is_complete(self) -> None:
        """Test checking if paper is complete."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint.mark_complete("paper1")

        assert checkpoint.is_complete("paper1") is True
        assert checkpoint.is_complete("paper2") is False

    def test_is_failed(self) -> None:
        """Test checking if paper has failed."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint.mark_failed("paper1", "Error")

        assert checkpoint.is_failed("paper1") is True
        assert checkpoint.is_failed("paper2") is False

    def test_should_skip(self) -> None:
        """Test should_skip logic."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint.mark_complete("paper1")
        checkpoint.mark_failed("paper2", "Error")

        # Only completed papers should be skipped
        assert checkpoint.should_skip("paper1") is True
        assert checkpoint.should_skip("paper2") is False  # Failed can retry
        assert checkpoint.should_skip("paper3") is False

    def test_config_hash_detection(self) -> None:
        """Test config hash for detecting changes."""
        config1 = {"source": "europepmc", "query": "test"}
        config2 = {"source": "europepmc", "query": "test"}  # Same content
        config3 = {"source": "europepmc", "query": "different"}  # Different

        checkpoint = FetchCheckpoint.create(
            config=config1,
            source="europepmc",
            total_expected=10,
        )

        assert checkpoint.validate_config(config2) is True
        assert checkpoint.validate_config(config3) is False

    def test_get_progress(self) -> None:
        """Test progress statistics."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=100,
        )

        # Initial progress
        progress = checkpoint.get_progress()
        assert progress["completed"] == 0
        assert progress["failed"] == 0
        assert progress["remaining"] == 100
        assert progress["total"] == 100
        assert progress["percent"] == 0

        # After some progress
        for i in range(25):
            checkpoint.mark_complete(f"paper{i}")
        for i in range(5):
            checkpoint.mark_failed(f"failed{i}", "Error")

        progress = checkpoint.get_progress()
        assert progress["completed"] == 25
        assert progress["failed"] == 5
        assert progress["remaining"] == 70
        assert progress["total"] == 100
        assert progress["percent"] == 25.0

    def test_str_representation(self) -> None:
        """Test string representation."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=100,
        )

        for i in range(10):
            checkpoint.mark_complete(f"paper{i}")

        s = str(checkpoint)
        assert "10/100 completed" in s
        assert "10.0%" in s

    def test_load_invalid_json(self, tmp_path: Path) -> None:
        """Test loading invalid JSON raises error."""
        checkpoint_path = tmp_path / "bad.json"
        checkpoint_path.write_text("not valid json")

        with pytest.raises(CheckpointError, match="Failed to load checkpoint"):
            FetchCheckpoint.load(checkpoint_path)

    def test_load_missing_fields(self, tmp_path: Path) -> None:
        """Test loading checkpoint with missing fields raises error."""
        checkpoint_path = tmp_path / "incomplete.json"
        checkpoint_path.write_text(json.dumps({"checkpoint_id": "test"}))

        with pytest.raises(CheckpointError, match="missing required field"):
            FetchCheckpoint.load(checkpoint_path)

    def test_save_creates_directories(self, tmp_path: Path) -> None:
        """Test save creates parent directories."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint_path = tmp_path / "nested" / "dirs" / "checkpoint.json"
        checkpoint.save(checkpoint_path)

        assert checkpoint_path.exists()

    @pytest.mark.usefixtures("windows_rename")
    def test_save_replaces_the_previous_save(self, tmp_path: Path) -> None:
        """Saving again overwrites the file, on Windows too."""
        checkpoint = FetchCheckpoint.create({}, "pmc", 2)
        checkpoint_path = get_checkpoint_path(tmp_path, "pmc")
        checkpoint.save(checkpoint_path)
        checkpoint.mark_complete("PMC1")

        checkpoint.save(checkpoint_path)

        assert FetchCheckpoint.load(checkpoint_path).completed == ["PMC1"]
        assert not checkpoint_path.with_suffix(".tmp").exists()

    def test_atomic_save(self, tmp_path: Path) -> None:
        """Test that save is atomic (via temp file)."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint_path = tmp_path / "checkpoint.json"
        checkpoint.save(checkpoint_path)

        # Temp file should not exist after save
        temp_path = checkpoint_path.with_suffix(".tmp")
        assert not temp_path.exists()
        assert checkpoint_path.exists()


class TestCheckpointHelpers:
    """Tests for checkpoint helper functions."""

    def test_get_checkpoint_path(self, tmp_path: Path) -> None:
        """Test getting checkpoint path."""
        path = get_checkpoint_path(tmp_path, "pmc")
        assert path == tmp_path / ".text-fetch" / "checkpoint-pmc.json"

    def test_load_checkpoint_if_exists_not_found(self, tmp_path: Path) -> None:
        """Test loading non-existent checkpoint returns None."""
        result = load_checkpoint_if_exists(tmp_path, "test")
        assert result is None

    def test_load_checkpoint_if_exists_found(self, tmp_path: Path) -> None:
        """Test loading existing checkpoint."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint_path = get_checkpoint_path(tmp_path, "test")
        checkpoint.save(checkpoint_path)

        loaded = load_checkpoint_if_exists(tmp_path, "test")
        assert loaded is not None
        assert loaded.checkpoint_id == checkpoint.checkpoint_id

    def test_load_checkpoint_if_exists_corrupted(self, tmp_path: Path) -> None:
        """Test loading corrupted checkpoint returns None."""
        checkpoint_path = get_checkpoint_path(tmp_path, "test")
        checkpoint_path.parent.mkdir(parents=True)
        checkpoint_path.write_text("corrupted data")

        result = load_checkpoint_if_exists(tmp_path, "test")
        assert result is None

    def test_clear_checkpoint(self, tmp_path: Path) -> None:
        """Test clearing checkpoint."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=10,
        )

        checkpoint_path = get_checkpoint_path(tmp_path, "test")
        checkpoint.save(checkpoint_path)

        assert checkpoint_path.exists()

        result = clear_checkpoint(tmp_path, "test")
        assert result is True
        assert not checkpoint_path.exists()

    def test_clear_checkpoint_not_found(self, tmp_path: Path) -> None:
        """Test clearing non-existent checkpoint returns False."""
        result = clear_checkpoint(tmp_path, "test")
        assert result is False


class TestPerSourceCheckpoints:
    """Each source keeps its own checkpoint file (#19)."""

    def test_sources_do_not_share_a_checkpoint(self, tmp_path: Path) -> None:
        """Clearing one source's checkpoint leaves another's in place."""
        for source in ("pmc", "europepmc"):
            checkpoint = FetchCheckpoint.create({}, source, 1)
            checkpoint.save(get_checkpoint_path(tmp_path, source))

        assert clear_checkpoint(tmp_path, "europepmc") is True

        assert load_checkpoint_if_exists(tmp_path, "europepmc") is None
        loaded = load_checkpoint_if_exists(tmp_path, "pmc")
        assert loaded is not None and loaded.source == "pmc"

    def test_refuses_another_sources_checkpoint(self, tmp_path: Path) -> None:
        """A file whose recorded source doesn't match is not resumed from."""
        checkpoint = FetchCheckpoint.create({}, "arxiv", 1)
        checkpoint.mark_complete("2401.00001")
        checkpoint.save(get_checkpoint_path(tmp_path, "pmc"))

        assert load_checkpoint_if_exists(tmp_path, "pmc") is None

    def test_old_shared_file_is_ignored(self, tmp_path: Path) -> None:
        """The checkpoint.json that every source shared is never read."""
        checkpoint = FetchCheckpoint.create({}, "pmc", 1)
        checkpoint.save(tmp_path / ".text-fetch" / "checkpoint.json")

        assert load_checkpoint_if_exists(tmp_path, "pmc") is None


class TestFinishCheckpoint:
    """A checkpoint is kept until every paper is complete (#19)."""

    def test_kept_while_a_paper_failed_or_was_not_reached(self, tmp_path: Path) -> None:
        """The saved file records what's done and what failed."""
        checkpoint = FetchCheckpoint.create({}, "pmc", 3)
        checkpoint.mark_complete("PMC1")
        checkpoint.mark_failed("PMC2", "HTTP 500")

        cleared = finish_checkpoint(checkpoint, tmp_path, ["PMC1", "PMC2", "PMC3"])

        assert cleared is False
        saved = load_checkpoint_if_exists(tmp_path, "pmc")
        assert saved is not None
        assert saved.completed == ["PMC1"]
        assert saved.is_failed("PMC2")

    def test_cleared_when_every_paper_is_complete(self, tmp_path: Path) -> None:
        """A finished fetch leaves no checkpoint behind."""
        checkpoint = FetchCheckpoint.create({}, "pmc", 2)
        checkpoint.save(get_checkpoint_path(tmp_path, "pmc"))
        checkpoint.mark_complete("PMC1")
        checkpoint.mark_complete("PMC2")

        assert finish_checkpoint(checkpoint, tmp_path, ["PMC1", "PMC2"]) is True
        assert not get_checkpoint_path(tmp_path, "pmc").exists()

    def test_retried_paper_is_no_longer_failed(self) -> None:
        """A paper that fails and then succeeds counts only as complete."""
        checkpoint = FetchCheckpoint.create({}, "pmc", 1)
        checkpoint.mark_failed("PMC1", "HTTP 500")

        checkpoint.mark_complete("PMC1")

        assert not checkpoint.is_failed("PMC1")
        assert checkpoint.get_progress()["failed"] == 0


class TestCheckpointSaveIntervals:
    """Tests for checkpoint save interval logic."""

    def test_should_save_count_interval(self) -> None:
        """Test save triggered by count interval."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=100,
        )

        # Reset tracking to set initial time
        checkpoint.reset_save_tracking()

        # Below interval
        for i in range(9):
            checkpoint.mark_complete(f"paper{i}")
        assert checkpoint.should_save() is False

        # At interval
        checkpoint.mark_complete("paper9")
        assert checkpoint.should_save() is True

    def test_save_if_needed(self, tmp_path: Path) -> None:
        """Test save_if_needed saves at interval."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=100,
        )

        checkpoint_path = tmp_path / "checkpoint.json"

        # Reset tracking
        checkpoint.reset_save_tracking()

        # Below interval - should not save
        for i in range(5):
            checkpoint.mark_complete(f"paper{i}")
        saved = checkpoint.save_if_needed(checkpoint_path)
        assert saved is False

        # At interval - should save
        for i in range(5, 10):
            checkpoint.mark_complete(f"paper{i}")
        saved = checkpoint.save_if_needed(checkpoint_path)
        assert saved is True
        assert checkpoint_path.exists()

    def test_reset_save_tracking(self) -> None:
        """Test resetting save tracking."""
        checkpoint = FetchCheckpoint.create(
            config={},
            source="test",
            total_expected=100,
        )

        # Add items to reach threshold
        for i in range(10):
            checkpoint.mark_complete(f"paper{i}")
        assert checkpoint.should_save() is True

        # Reset
        checkpoint.reset_save_tracking()
        assert checkpoint._save_counter == 0
